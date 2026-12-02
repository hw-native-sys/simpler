; ModuleID = 'ptoas.hivm.official.vector'
source_filename = "ptoas.hivm.official.vector"

declare <256 x i1> @llvm.hivm.pset.b32(i32)

declare <64 x i32> @llvm.hivm.vci.v64i32(i32, i32)

declare <64 x float> @llvm.hivm.vdups.z.v64f32(float, <256 x i1>, i32)

declare <64 x float> @llvm.hivm.vldsx1.v64f32(ptr addrspace(6), i32, i32, i32)

declare <64 x i32> @llvm.hivm.vdups.z.v64i32(i32, <256 x i1>, i32)

declare <64 x float> @llvm.hivm.vmul.s.x.v64f32(<64 x float>, <64 x float>, <256 x i1>)

declare <256 x i1> @llvm.hivm.vcmp.eq.u.z.v64i32(<64 x i32>, <64 x i32>, <256 x i1>)

declare <64 x float> @llvm.hivm.vadd.s.x.v64f32(<64 x float>, <64 x float>, <256 x i1>)

declare <64 x float> @llvm.hivm.vcadd.s.x.v64f32.v64f32(<64 x float>, <256 x i1>)

declare <64 x float> @llvm.hivm.vdup.z.v64f32(<64 x float>, <256 x i1>, i32)

declare <64 x float> @llvm.hivm.vsel.v64f32(<64 x float>, <64 x float>, <256 x i1>)

declare <64 x float> @llvm.hivm.vmuls.s.x.v64f32(<64 x float>, float, <256 x i1>)

declare <64 x float> @llvm.hivm.vadds.s.x.v64f32(<64 x float>, float, <256 x i1>)

declare void @llvm.hivm.vstsx1.v64f32(<64 x float>, ptr addrspace(6), i32, i32, i32, <256 x i1>)

declare void @llvm.hivm.mem.bar.vv.all()

define void @__pypto_vf_norm_rope_publish__2_36(ptr addrspace(6) %0, i64 %1) #0 {
  %3 = getelementptr float, ptr addrspace(6) %0, i64 10944
  br label %4

4:                                                ; preds = %aivscope.latch, %2
  %5 = phi i64 [ %52, %aivscope.latch ], [ 0, %2 ]
  %6 = icmp slt i64 %5, 1
  br i1 %6, label %7, label %53

7:                                                ; preds = %4
  %8 = call <256 x i1> @llvm.hivm.pset.b32(i32 0)
  %9 = call <64 x i32> @llvm.hivm.vci.v64i32(i32 0, i32 0)
  %10 = call <256 x i1> @llvm.hivm.pset.b32(i32 4)
  %11 = call <64 x float> @llvm.hivm.vdups.z.v64f32(float 0.000000e+00, <256 x i1> %8, i32 1)
  br label %12

12:                                               ; preds = %42, %7
  %13 = phi i64 [ %50, %42 ], [ 0, %7 ]
  %14 = icmp slt i64 %13, %1
  br i1 %14, label %15, label %51

15:                                               ; preds = %12
  %16 = mul i64 %13, 512
  br label %17

17:                                               ; preds = %21, %15
  %18 = phi i16 [ %41, %21 ], [ 0, %15 ]
  %19 = phi <64 x float> [ %40, %21 ], [ %11, %15 ]
  %20 = icmp slt i16 %18, 4
  br i1 %20, label %21, label %42

21:                                               ; preds = %17
  %22 = sext i16 %18 to i64
  %23 = mul i64 %22, 64
  %24 = add i64 %16, %23
  %25 = add i64 %24, 256
  %26 = mul i64 %24, 4
  %27 = getelementptr i8, ptr addrspace(6) %0, i64 %26
  %28 = call <64 x float> @llvm.hivm.vldsx1.v64f32(ptr addrspace(6) %27, i32 0, i32 0, i32 0)
  %29 = mul i64 %25, 4
  %30 = getelementptr i8, ptr addrspace(6) %0, i64 %29
  %31 = call <64 x float> @llvm.hivm.vldsx1.v64f32(ptr addrspace(6) %30, i32 0, i32 0, i32 0)
  %32 = trunc i64 %22 to i32
  %33 = call <64 x i32> @llvm.hivm.vdups.z.v64i32(i32 %32, <256 x i1> %8, i32 1)
  %34 = call <64 x float> @llvm.hivm.vmul.s.x.v64f32(<64 x float> %28, <64 x float> %28, <256 x i1> %8)
  %35 = call <64 x float> @llvm.hivm.vmul.s.x.v64f32(<64 x float> %31, <64 x float> %31, <256 x i1> %8)
  %36 = call <256 x i1> @llvm.hivm.vcmp.eq.u.z.v64i32(<64 x i32> %9, <64 x i32> %33, <256 x i1> %8)
  %37 = call <64 x float> @llvm.hivm.vadd.s.x.v64f32(<64 x float> %34, <64 x float> %35, <256 x i1> %8)
  %38 = call <64 x float> @llvm.hivm.vcadd.s.x.v64f32.v64f32(<64 x float> %37, <256 x i1> %8)
  %39 = call <64 x float> @llvm.hivm.vdup.z.v64f32(<64 x float> %38, <256 x i1> %8, i32 1)
  %40 = call <64 x float> @llvm.hivm.vsel.v64f32(<64 x float> %39, <64 x float> %19, <256 x i1> %36)
  %41 = add i16 %18, 1
  br label %17

42:                                               ; preds = %17
  %43 = call <64 x float> @llvm.hivm.vcadd.s.x.v64f32.v64f32(<64 x float> %19, <256 x i1> %10)
  %44 = mul i64 %13, 64
  %45 = call <64 x float> @llvm.hivm.vdup.z.v64f32(<64 x float> %43, <256 x i1> %8, i32 1)
  %46 = call <64 x float> @llvm.hivm.vmuls.s.x.v64f32(<64 x float> %45, float 0x3F60000000000000, <256 x i1> %8)
  %47 = call <64 x float> @llvm.hivm.vadds.s.x.v64f32(<64 x float> %46, float 0x3EB0C6F7A0000000, <256 x i1> %8)
  %48 = mul i64 %44, 4
  %49 = getelementptr i8, ptr addrspace(6) %3, i64 %48
  call void @llvm.hivm.vstsx1.v64f32(<64 x float> %47, ptr addrspace(6) %49, i32 0, i32 2, i32 0, <256 x i1> %8)
  call void @llvm.hivm.mem.bar.vv.all()
  %50 = add i64 %13, 1
  br label %12

51:                                               ; preds = %12
  br label %aivscope.latch

aivscope.latch:                                   ; preds = %51
  %52 = add i64 %5, 1
  br label %4, !llvm.loop !1

53:                                               ; preds = %4
  ret void
}

attributes #0 = { "target-cpu"="dav-c310-vec" "target-features"="+ATOMIC,+ArchV130,+AregRedefinable,+ArithmeticBf16,+AtomicForB8 ,+F8e4m3,+F8e5m2,+F8e8m0,+FFTSBlk,+Fp4e1m2x2,+Fp4e2m1x2,+LDExtRefine,+MOVX8,+SPR7bits,+SyncV,+dav-c310-vec" }

!llvm.module.flags = !{!0}
!hivm.annotations = !{}

!0 = !{i32 2, !"Debug Info Version", i32 3}
!1 = distinct !{!1, !2}
!2 = !{!"llvm.loop.aivector_scope"}
