; ModuleID = 'ptoas.hivm.official.vector'
source_filename = "ptoas.hivm.official.vector"

declare <256 x i1> @llvm.hivm.pset.b32(i32)

declare <256 x i1> @llvm.hivm.pset.b16(i32)

declare <256 x i1> @llvm.hivm.pset.b8(i32)

declare <64 x i32> @llvm.hivm.vdups.z.v64i32(i32, <256 x i1>, i32)

declare <128 x i16> @llvm.hivm.vldsx1.v128i16(ptr addrspace(6), i32, i32, i32)

declare <64 x i32> @llvm.hivm.vci.v64i32(i32, i32)

declare <64 x i32> @llvm.hivm.vshrs.u.x.v64i32(<64 x i32>, i16, <256 x i1>)

declare <64 x i32> @llvm.hivm.vand.x.v64i32(<64 x i32>, <64 x i32>, <256 x i1>)

declare <128 x i16> @llvm.hivm.vpack.x.v64i32(<64 x i32>, i32)

declare <256 x i8> @llvm.hivm.vpack.x.v128i16(<128 x i16>, i32)

declare <256 x i1> @llvm.hivm.vcmp.lt.s.z.v64i32(<64 x i32>, <64 x i32>, <256 x i1>)

declare <256 x i1> @llvm.hivm.vcmp.eq.u.z.v64i32(<64 x i32>, <64 x i32>, <256 x i1>)

declare <256 x i1> @llvm.hivm.pand.z(<256 x i1>, <256 x i1>, <256 x i1>)

declare <256 x i1> @llvm.hivm.ppack.z(<256 x i1>, i32)

declare <128 x i16> @llvm.hivm.chistv2.m(<128 x i16>, <256 x i8>, <256 x i1>, i32)

declare void @llvm.hivm.vstsx1.v128i16(<128 x i16>, ptr addrspace(6), i32, i32, i32, <256 x i1>)

declare void @llvm.hivm.mem.bar.vv.all()

define void @__pypto_vf_idx_topk_shards_reg_1(ptr addrspace(6) %0, i32 %1, i32 %2, i32 %3) #0 {
  %5 = getelementptr i16, ptr addrspace(6) %0, i64 25600
  br label %6

6:                                                ; preds = %aivscope.latch, %4
  %7 = phi i64 [ %46, %aivscope.latch ], [ 0, %4 ]
  %8 = icmp slt i64 %7, 1
  br i1 %8, label %9, label %47

9:                                                ; preds = %6
  %10 = call <256 x i1> @llvm.hivm.pset.b32(i32 0)
  %11 = sext i32 %1 to i64
  %12 = call <256 x i1> @llvm.hivm.pset.b16(i32 0)
  %13 = call <256 x i1> @llvm.hivm.pset.b8(i32 8)
  %14 = call <256 x i1> @llvm.hivm.pset.b8(i32 0)
  %15 = call <64 x i32> @llvm.hivm.vdups.z.v64i32(i32 255, <256 x i1> %10, i32 1)
  %16 = call <64 x i32> @llvm.hivm.vdups.z.v64i32(i32 %2, <256 x i1> %10, i32 1)
  %17 = call <64 x i32> @llvm.hivm.vdups.z.v64i32(i32 %3, <256 x i1> %10, i32 1)
  br label %18

18:                                               ; preds = %21, %9
  %19 = phi i64 [ %44, %21 ], [ 0, %9 ]
  %20 = icmp slt i64 %19, %11
  br i1 %20, label %21, label %45

21:                                               ; preds = %18
  %22 = mul i64 %19, 64
  %23 = trunc i64 %22 to i32
  %24 = mul i64 %22, 2
  %25 = getelementptr i8, ptr addrspace(6) %5, i64 %24
  %26 = call <128 x i16> @llvm.hivm.vldsx1.v128i16(ptr addrspace(6) %25, i32 0, i32 14, i32 0)
  %27 = call <64 x i32> @llvm.hivm.vci.v64i32(i32 %23, i32 0)
  %28 = call <128 x i16> @llvm.hivm.vldsx1.v128i16(ptr addrspace(6) %0, i32 0, i32 0, i32 0)
  %29 = call <128 x i16> @llvm.hivm.vldsx1.v128i16(ptr addrspace(6) %0, i32 256, i32 0, i32 0)
  %30 = bitcast <128 x i16> %26 to <64 x i32>
  %31 = call <64 x i32> @llvm.hivm.vshrs.u.x.v64i32(<64 x i32> %30, i16 8, <256 x i1> %10)
  %32 = call <64 x i32> @llvm.hivm.vand.x.v64i32(<64 x i32> %30, <64 x i32> %15, <256 x i1> %10)
  %33 = bitcast <64 x i32> %32 to <256 x i8>
  %34 = call <128 x i16> @llvm.hivm.vpack.x.v64i32(<64 x i32> %32, i32 0)
  %35 = call <256 x i8> @llvm.hivm.vpack.x.v128i16(<128 x i16> %34, i32 0)
  %36 = call <256 x i1> @llvm.hivm.vcmp.lt.s.z.v64i32(<64 x i32> %27, <64 x i32> %16, <256 x i1> %10)
  %37 = call <256 x i1> @llvm.hivm.vcmp.eq.u.z.v64i32(<64 x i32> %31, <64 x i32> %17, <256 x i1> %10)
  %38 = call <256 x i1> @llvm.hivm.pand.z(<256 x i1> %36, <256 x i1> %37, <256 x i1> %10)
  %39 = call <256 x i1> @llvm.hivm.ppack.z(<256 x i1> %38, i32 0)
  %40 = call <256 x i1> @llvm.hivm.ppack.z(<256 x i1> %39, i32 0)
  %41 = call <256 x i1> @llvm.hivm.pand.z(<256 x i1> %40, <256 x i1> %13, <256 x i1> %14)
  %42 = call <128 x i16> @llvm.hivm.chistv2.m(<128 x i16> %28, <256 x i8> %35, <256 x i1> %41, i32 0)
  %43 = call <128 x i16> @llvm.hivm.chistv2.m(<128 x i16> %29, <256 x i8> %35, <256 x i1> %41, i32 1)
  call void @llvm.hivm.vstsx1.v128i16(<128 x i16> %42, ptr addrspace(6) %0, i32 0, i32 1, i32 0, <256 x i1> %12)
  call void @llvm.hivm.vstsx1.v128i16(<128 x i16> %43, ptr addrspace(6) %0, i32 256, i32 1, i32 0, <256 x i1> %12)
  call void @llvm.hivm.mem.bar.vv.all()
  %44 = add i64 %19, 1
  br label %18

45:                                               ; preds = %18
  br label %aivscope.latch

aivscope.latch:                                   ; preds = %45
  %46 = add i64 %7, 1
  br label %6, !llvm.loop !1

47:                                               ; preds = %6
  ret void
}

attributes #0 = { "target-cpu"="dav-c310-vec" "target-features"="+ATOMIC,+ArchV130,+AregRedefinable,+ArithmeticBf16,+AtomicForB8 ,+F8e4m3,+F8e5m2,+F8e8m0,+FFTSBlk,+Fp4e1m2x2,+Fp4e2m1x2,+LDExtRefine,+MOVX8,+SPR7bits,+SyncV,+dav-c310-vec" }

!llvm.module.flags = !{!0}
!hivm.annotations = !{}

!0 = !{i32 2, !"Debug Info Version", i32 3}
!1 = distinct !{!1, !2}
!2 = !{!"llvm.loop.aivector_scope"}
