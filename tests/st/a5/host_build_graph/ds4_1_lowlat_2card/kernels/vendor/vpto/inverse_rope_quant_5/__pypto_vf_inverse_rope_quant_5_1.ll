; ModuleID = 'ptoas.hivm.official.vector'
source_filename = "ptoas.hivm.official.vector"

declare <256 x i1> @llvm.hivm.pset.b32(i32)

declare <64 x i32> @llvm.hivm.vci.v64i32(i32, i32)

declare <128 x i16> @llvm.hivm.vci.v128i16(i16, i32)

declare <256 x i1> @llvm.hivm.pset.b16(i32)

declare <64 x i32> @llvm.hivm.vshrs.u.x.v64i32(<64 x i32>, i16, <256 x i1>)

declare <64 x i32> @llvm.hivm.vdups.z.v64i32(i32, <256 x i1>, i32)

declare <128 x i16> @llvm.hivm.vgather2.v300.v256u8(ptr addrspace(6), <64 x i32>, <256 x i1>)

declare <64 x i32> @llvm.hivm.vldsx1.v64i32(ptr addrspace(6), i32, i32, i32)

declare <64 x i32> @llvm.hivm.vzunpack.v64i32(<128 x i16>, i32)

declare <64 x i32> @llvm.hivm.vcvtii.u162u32.x(<128 x i16>, <256 x i1>, i32)

declare <256 x i1> @llvm.hivm.vcmp.ne.u.z.v64i32(<64 x i32>, <64 x i32>, <256 x i1>)

declare <64 x i32> @llvm.hivm.vsel.v64i32(<64 x i32>, <64 x i32>, <256 x i1>)

declare <64 x i32> @llvm.hivm.vselr.v64i32(<64 x i32>, <64 x i32>)

declare <64 x i32> @llvm.hivm.vand.x.v64i32(<64 x i32>, <64 x i32>, <256 x i1>)

declare void @llvm.hivm.vstsx1.v64i32(<64 x i32>, ptr addrspace(6), i32, i32, i32, <256 x i1>)

declare void @llvm.hivm.mem.bar.vv.all()

define void @__pypto_vf_inverse_rope_quant_5_1(ptr addrspace(6) %0, i32 %1) #0 {
  %3 = getelementptr i8, ptr addrspace(6) %0, i64 24576
  br label %4

4:                                                ; preds = %aivscope.latch, %2
  %5 = phi i64 [ %42, %aivscope.latch ], [ 0, %2 ]
  %6 = icmp slt i64 %5, 1
  br i1 %6, label %7, label %43

7:                                                ; preds = %4
  %8 = call <256 x i1> @llvm.hivm.pset.b32(i32 0)
  %9 = call <64 x i32> @llvm.hivm.vci.v64i32(i32 0, i32 0)
  %10 = sext i32 %1 to i64
  %11 = mul i64 %10, 2
  %12 = call <128 x i16> @llvm.hivm.vci.v128i16(i16 0, i32 0)
  %13 = call <256 x i1> @llvm.hivm.pset.b16(i32 5)
  %14 = call <256 x i1> @llvm.hivm.pset.b16(i32 6)
  %15 = call <64 x i32> @llvm.hivm.vshrs.u.x.v64i32(<64 x i32> %9, i16 3, <256 x i1> %8)
  %16 = call <64 x i32> @llvm.hivm.vdups.z.v64i32(i32 -1, <256 x i1> %8, i32 1)
  %17 = call <64 x i32> @llvm.hivm.vdups.z.v64i32(i32 -2139062144, <256 x i1> %8, i32 1)
  %18 = call <64 x i32> @llvm.hivm.vdups.z.v64i32(i32 0, <256 x i1> %8, i32 1)
  br label %19

19:                                               ; preds = %22, %7
  %20 = phi i64 [ %40, %22 ], [ 0, %7 ]
  %21 = icmp slt i64 %20, %11
  br i1 %21, label %22, label %41

22:                                               ; preds = %19
  %23 = mul i64 %20, 8
  %24 = getelementptr i8, ptr addrspace(6) %3, i64 %23
  %25 = bitcast <128 x i16> %12 to <64 x i32>
  %26 = call <128 x i16> @llvm.hivm.vgather2.v300.v256u8(ptr addrspace(6) %24, <64 x i32> %25, <256 x i1> %13)
  %27 = mul i64 %20, 64
  %28 = mul i64 %27, 4
  %29 = getelementptr i8, ptr addrspace(6) %0, i64 %28
  %30 = call <64 x i32> @llvm.hivm.vldsx1.v64i32(ptr addrspace(6) %29, i32 0, i32 0, i32 0)
  %31 = call <64 x i32> @llvm.hivm.vzunpack.v64i32(<128 x i16> %26, i32 0)
  %32 = bitcast <64 x i32> %31 to <128 x i16>
  %33 = call <64 x i32> @llvm.hivm.vcvtii.u162u32.x(<128 x i16> %32, <256 x i1> %14, i32 0)
  %34 = call <256 x i1> @llvm.hivm.vcmp.ne.u.z.v64i32(<64 x i32> %33, <64 x i32> %18, <256 x i1> %8)
  %35 = call <64 x i32> @llvm.hivm.vsel.v64i32(<64 x i32> %16, <64 x i32> %17, <256 x i1> %34)
  %36 = call <64 x i32> @llvm.hivm.vselr.v64i32(<64 x i32> %35, <64 x i32> %15)
  %37 = call <64 x i32> @llvm.hivm.vand.x.v64i32(<64 x i32> %30, <64 x i32> %36, <256 x i1> %8)
  %38 = mul i64 %27, 4
  %39 = getelementptr i8, ptr addrspace(6) %0, i64 %38
  call void @llvm.hivm.vstsx1.v64i32(<64 x i32> %37, ptr addrspace(6) %39, i32 0, i32 2, i32 0, <256 x i1> %8)
  call void @llvm.hivm.mem.bar.vv.all()
  %40 = add i64 %20, 1
  br label %19

41:                                               ; preds = %19
  br label %aivscope.latch

aivscope.latch:                                   ; preds = %41
  %42 = add i64 %5, 1
  br label %4, !llvm.loop !1

43:                                               ; preds = %4
  ret void
}

attributes #0 = { "target-cpu"="dav-c310-vec" "target-features"="+ATOMIC,+ArchV130,+AregRedefinable,+ArithmeticBf16,+AtomicForB8 ,+F8e4m3,+F8e5m2,+F8e8m0,+FFTSBlk,+Fp4e1m2x2,+Fp4e2m1x2,+LDExtRefine,+MOVX8,+SPR7bits,+SyncV,+dav-c310-vec" }

!llvm.module.flags = !{!0}
!hivm.annotations = !{}

!0 = !{i32 2, !"Debug Info Version", i32 3}
!1 = distinct !{!1, !2}
!2 = !{!"llvm.loop.aivector_scope"}
