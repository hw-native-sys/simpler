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

define void @__pypto_vf_quant_o_vf_pypto_2_2(ptr addrspace(6) %0, i64 %1) #0 {
  %3 = getelementptr i8, ptr addrspace(6) %0, i64 123040
  br label %4

4:                                                ; preds = %aivscope.latch, %2
  %5 = phi i64 [ %41, %aivscope.latch ], [ 0, %2 ]
  %6 = icmp slt i64 %5, 1
  br i1 %6, label %7, label %42

7:                                                ; preds = %4
  %8 = call <256 x i1> @llvm.hivm.pset.b32(i32 0)
  %9 = call <64 x i32> @llvm.hivm.vci.v64i32(i32 0, i32 0)
  %10 = mul i64 %1, 2
  %11 = call <128 x i16> @llvm.hivm.vci.v128i16(i16 0, i32 0)
  %12 = call <256 x i1> @llvm.hivm.pset.b16(i32 5)
  %13 = call <256 x i1> @llvm.hivm.pset.b16(i32 6)
  %14 = call <64 x i32> @llvm.hivm.vshrs.u.x.v64i32(<64 x i32> %9, i16 3, <256 x i1> %8)
  %15 = call <64 x i32> @llvm.hivm.vdups.z.v64i32(i32 -1, <256 x i1> %8, i32 1)
  %16 = call <64 x i32> @llvm.hivm.vdups.z.v64i32(i32 -2139062144, <256 x i1> %8, i32 1)
  %17 = call <64 x i32> @llvm.hivm.vdups.z.v64i32(i32 0, <256 x i1> %8, i32 1)
  br label %18

18:                                               ; preds = %21, %7
  %19 = phi i64 [ %39, %21 ], [ 0, %7 ]
  %20 = icmp slt i64 %19, %10
  br i1 %20, label %21, label %40

21:                                               ; preds = %18
  %22 = mul i64 %19, 8
  %23 = getelementptr i8, ptr addrspace(6) %3, i64 %22
  %24 = bitcast <128 x i16> %11 to <64 x i32>
  %25 = call <128 x i16> @llvm.hivm.vgather2.v300.v256u8(ptr addrspace(6) %23, <64 x i32> %24, <256 x i1> %12)
  %26 = mul i64 %19, 64
  %27 = mul i64 %26, 4
  %28 = getelementptr i8, ptr addrspace(6) %0, i64 %27
  %29 = call <64 x i32> @llvm.hivm.vldsx1.v64i32(ptr addrspace(6) %28, i32 0, i32 0, i32 0)
  %30 = call <64 x i32> @llvm.hivm.vzunpack.v64i32(<128 x i16> %25, i32 0)
  %31 = bitcast <64 x i32> %30 to <128 x i16>
  %32 = call <64 x i32> @llvm.hivm.vcvtii.u162u32.x(<128 x i16> %31, <256 x i1> %13, i32 0)
  %33 = call <256 x i1> @llvm.hivm.vcmp.ne.u.z.v64i32(<64 x i32> %32, <64 x i32> %17, <256 x i1> %8)
  %34 = call <64 x i32> @llvm.hivm.vsel.v64i32(<64 x i32> %15, <64 x i32> %16, <256 x i1> %33)
  %35 = call <64 x i32> @llvm.hivm.vselr.v64i32(<64 x i32> %34, <64 x i32> %14)
  %36 = call <64 x i32> @llvm.hivm.vand.x.v64i32(<64 x i32> %29, <64 x i32> %35, <256 x i1> %8)
  %37 = mul i64 %26, 4
  %38 = getelementptr i8, ptr addrspace(6) %0, i64 %37
  call void @llvm.hivm.vstsx1.v64i32(<64 x i32> %36, ptr addrspace(6) %38, i32 0, i32 2, i32 0, <256 x i1> %8)
  call void @llvm.hivm.mem.bar.vv.all()
  %39 = add i64 %19, 1
  br label %18

40:                                               ; preds = %18
  br label %aivscope.latch

aivscope.latch:                                   ; preds = %40
  %41 = add i64 %5, 1
  br label %4, !llvm.loop !1

42:                                               ; preds = %4
  ret void
}

attributes #0 = { "target-cpu"="dav-c310-vec" "target-features"="+ATOMIC,+ArchV130,+AregRedefinable,+ArithmeticBf16,+AtomicForB8 ,+F8e4m3,+F8e5m2,+F8e8m0,+FFTSBlk,+Fp4e1m2x2,+Fp4e2m1x2,+LDExtRefine,+MOVX8,+SPR7bits,+SyncV,+dav-c310-vec" }

!llvm.module.flags = !{!0}
!hivm.annotations = !{}

!0 = !{i32 2, !"Debug Info Version", i32 3}
!1 = distinct !{!1, !2}
!2 = !{!"llvm.loop.aivector_scope"}
